#include "genome_widget.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

/*****************************************************************************/
/**
  * @brief Population for the spread of every gene
 **
******************************************************************************/
void GenomeWidget::SetEntityFactory( EntityFactory& factory )
{
    m_entityFactory = &factory;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GenomeWidget::SetObject( smart_ptr<codeframe::ObjectNode> obj )
{
    m_objEntity = smart_dynamic_pointer_cast<Entity>(obj);
}

/*****************************************************************************/
/**
  * @brief A removed creature is shown no more
 **
******************************************************************************/
void GenomeWidget::OnObjectDisposed( smart_ptr<codeframe::ObjectNode> obj )
{
    if (static_cast<codeframe::ObjectNode*>(smart_ptr_getRaw(m_objEntity)) == smart_ptr_getRaw(obj))
    {
        m_objEntity = smart_ptr<Entity>(nullptr);
    }
}

/*****************************************************************************/
/**
  * @brief Position 0..1 of a value in the gene range, logarithmic for ranges
  *        over orders of magnitude
 **
******************************************************************************/
float GenomeWidget::BarPosition( const EntityFactory::Gene& gene, const float value )
{
    const float clamped = std::clamp(value, gene.minValue, gene.maxValue);

    if (gene.logScale && (gene.minValue > 0.0F))
    {
        return std::log(clamped / gene.minValue) / std::log(gene.maxValue / gene.minValue);
    }

    const float range = gene.maxValue - gene.minValue;
    return (range > 0.0F) ? ((clamped - gene.minValue) / range) : 0.0F;
}

/*****************************************************************************/
/**
  * @brief Marker colour of the creature, one per gene group
 **
******************************************************************************/
ImU32 GenomeWidget::GroupColor( const char* group )
{
    if (std::strcmp(group, "Brain")  == 0) { return IM_COL32(255, 140,  60, 255); }
    if (std::strcmp(group, "Senses") == 0) { return IM_COL32( 80, 200, 255, 255); }
    return IM_COL32(120, 230, 100, 255);
}

/*****************************************************************************/
/**
  * @brief Minimum, maximum and mean of a gene over the living population
 **
******************************************************************************/
GenomeWidget::Spread GenomeWidget::PopulationSpread( const EntityFactory::Gene& gene, const std::vector<Entity*>& population )
{
    Spread spread;
    float  sum = 0.0F;

    for (Entity* entity : population)
    {
        const float value = gene.get(*entity);

        spread.minValue = (spread.count == 0U) ? value : std::min(spread.minValue, value);
        spread.maxValue = (spread.count == 0U) ? value : std::max(spread.maxValue, value);
        sum += value;
        spread.count++;
    }

    spread.mean = (spread.count > 0U) ? (sum / spread.count) : 0.0F;
    return spread;
}

/*****************************************************************************/
/**
  * @brief Lineage and performance: generation, age, meals, fitness and the
  *        rank of the fitness in the population
 **
******************************************************************************/
void GenomeWidget::DrawHeader( Entity& entity, const std::vector<Entity*>& population ) const
{
    const float fitness = EntityFactory::Fitness(entity);
    uint32_t    rank    = 1U;

    for (Entity* other : population)
    {
        if ((other != &entity) && (EntityFactory::Fitness(*other) > fitness))
        {
            rank++;
        }
    }

    ImGui::Text("%s", entity.Identity().ObjectName().c_str());
    ImGui::Text("Generation %d    Age %.0f s    Meals %u", (int)entity.Generation,
                entity.Energy().GetAgeSteps() / 60.0F, entity.Energy().GetMeals());
    ImGui::Text("Energy %.0f / %.0f    Gained %.0f", (float)entity.Energy().Energy,
                (float)entity.Energy().FullEnergy, entity.Energy().GetEnergyGained());
    ImGui::Text("Fitness %.1f    rank %u of %u", fitness, rank, (unsigned int)population.size());
    if (ImGui::IsItemHovered())
    {
        ImGui::SetTooltip("Fitness = energy gained + 0.001 per step alive");
    }

    ImGui::Spacing();
    ImGui::TextColored(ImVec4(0.6F, 0.6F, 0.6F, 1.0F), "Bar: gene range, grey = population, white = mean");
}

/*****************************************************************************/
/**
  * @brief One gene row: name, value and the bar with the population spread
 **
******************************************************************************/
void GenomeWidget::DrawGene( const EntityFactory::Gene& gene, const float value, const Spread& spread ) const
{
    const bool inherited = (gene.mutation != EntityFactory::Gene::Mutation::NONE);

    auto tooltip = [&]()
    {
        if (ImGui::IsItemHovered())
        {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(gene.description);
            ImGui::Text("Range %.4g .. %.4g%s", gene.minValue, gene.maxValue, gene.logScale ? " (logarithmic)" : "");
            ImGui::Text("Population %.4g .. %.4g, mean %.4g (%u creatures)", spread.minValue, spread.maxValue, spread.mean, spread.count);
            if (inherited == false)
            {
                ImGui::TextUnformatted("Not inherited yet, every creature has the default");
            }
            ImGui::EndTooltip();
        }
    };

    ImGui::TableNextRow();

    ImGui::TableSetColumnIndex(0);
    if (inherited)
    {
        ImGui::TextUnformatted(gene.name);
    }
    else
    {
        ImGui::TextDisabled("%s *", gene.name);
    }
    tooltip();

    ImGui::TableSetColumnIndex(1);
    ImGui::Text("%.4g", value);
    tooltip();

    ImGui::TableSetColumnIndex(2);

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float  width  = std::max(ImGui::GetContentRegionAvail().x, 20.0F);
    const float  top    = origin.y + 2.0F;
    const float  bottom = top + BAR_HEIGHT;
    ImDrawList*  draw   = ImGui::GetWindowDrawList();

    auto xOf = [&](const float v) { return origin.x + BarPosition(gene, v) * width; };

    draw->AddRectFilled(ImVec2(origin.x, top), ImVec2(origin.x + width, bottom), IM_COL32(40, 40, 45, 255));

    if (spread.count > 0U)
    {
        draw->AddRectFilled(ImVec2(xOf(spread.minValue), top + 2.0F), ImVec2(std::max(xOf(spread.maxValue), xOf(spread.minValue) + 1.0F), bottom - 2.0F),
                            IM_COL32(110, 110, 120, 255));
        draw->AddLine(ImVec2(xOf(spread.mean), top), ImVec2(xOf(spread.mean), bottom), IM_COL32(255, 255, 255, 200), 1.0F);
    }

    const float x = xOf(value);
    draw->AddRectFilled(ImVec2(x - 2.0F, top - 1.0F), ImVec2(x + 2.0F, bottom + 1.0F),
                        inherited ? GroupColor(gene.group) : IM_COL32(150, 150, 150, 255));

    ImGui::Dummy(ImVec2(width, BAR_HEIGHT + 4.0F));
    tooltip();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void GenomeWidget::Draw( const char* title, bool* p_open )
{
    ImGui::SetNextWindowSize(ImVec2(460, 540), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(title, p_open))
    {
        ImGui::End();
        return;
    }

    if ((m_entityFactory == nullptr) || (smart_ptr_isValid(m_objEntity) == false))
    {
        ImGui::TextUnformatted("Select a creature to see its genome.");
        ImGui::End();
        return;
    }

    // Living population for the spread, creatures that have started
    std::vector<Entity*> population;
    for (unsigned int n = 0U; n < m_entityFactory->Count(); n++)
    {
        Entity* entity = static_cast<Entity*>(smart_ptr_getRaw(m_entityFactory->Get(n)));

        if ((entity != nullptr) && entity->Energy().IsInitialized())
        {
            population.push_back(entity);
        }
    }

    Entity& entity = *m_objEntity;

    DrawHeader(entity, population);

    static const char* GROUPS[] = { "Brain", "Senses", "Body" };

    for (const char* group : GROUPS)
    {
        ImGui::SeparatorText(group);

        if (ImGui::BeginTable(group, 3))
        {
            ImGui::TableSetupColumn("Gene" , ImGuiTableColumnFlags_WidthFixed, NAME_WIDTH);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, VALUE_WIDTH);
            ImGui::TableSetupColumn("Range", ImGuiTableColumnFlags_WidthStretch);

            for (const EntityFactory::Gene& gene : EntityFactory::Genes())
            {
                if (std::strcmp(gene.group, group) == 0)
                {
                    DrawGene(gene, gene.get(entity), PopulationSpread(gene, population));
                }
            }

            ImGui::EndTable();
        }
    }

    ImGui::Spacing();
    ImGui::TextDisabled("* not inherited yet    mutation strength %.3g", (float)m_entityFactory->MutationRate);

    ImGui::End();
}
