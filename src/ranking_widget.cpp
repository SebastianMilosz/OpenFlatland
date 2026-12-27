#include "ranking_widget.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
RankingWidget::RankingWidget( sf::RenderWindow& window ) :
    m_window( window )
{
}

/*****************************************************************************/
/**
  * @brief Selection made anywhere (world, this list) marks its row
 **
******************************************************************************/
void RankingWidget::SetObject( smart_ptr<codeframe::ObjectNode> obj )
{
    m_selected = smart_ptr_getRaw( obj );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void RankingWidget::OnObjectDisposed( smart_ptr<codeframe::ObjectNode> obj )
{
    if (m_selected == smart_ptr_getRaw( obj ))
    {
        m_selected = nullptr;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void RankingWidget::CenterViewOn( Entity& entity )
{
    const b2Body* body = entity.GetDescriptor().Body;

    if ((const b2Body*)nullptr == body)
    {
        return;
    }

    const b2Vec2 position = PhysicsBody::sDescriptor::Meters2Pixels( body->GetPosition() );
    sf::View     view     = m_window.getView();

    view.setCenter( { position.x, position.y } );
    m_window.setView( view );
}

/*****************************************************************************/
/**
  * @brief Table of the living creatures, best first
 **
******************************************************************************/
void RankingWidget::Draw( const char* title, bool* p_open )
{
    ImGui::SetNextWindowSize( ImVec2( 470.0F, 400.0F ), ImGuiCond_FirstUseEver );

    if (ImGui::Begin( title, p_open ) == false)
    {
        ImGui::End();
        return;
    }

    if (m_entityFactory == nullptr)
    {
        ImGui::End();
        return;
    }

    std::vector<Row> rows;

    for (unsigned int n = 0U; n < m_entityFactory->Count(); n++)
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( m_entityFactory->Get( n ) );

        if (smart_ptr_isValid( entity ) && entity->Energy().IsInitialized() && ((const b2Body*)nullptr != entity->GetDescriptor().Body))
        {
            const b2Vec2   position = PhysicsBody::sDescriptor::Meters2Pixels( entity->GetDescriptor().Body->GetPosition() );
            const uint32_t zone     = (m_zones != nullptr) ? m_zones->ZoneOf( position.x, position.y ) : 0U;

            rows.push_back( { smart_ptr_getRaw( entity ), EntityFactory::Fitness( *entity ), zone } );
        }
    }

    std::sort( rows.begin(), rows.end(), []( const Row& a, const Row& b ) { return a.fitness > b.fitness; } );

    ImGui::Text( "%u living creatures, best first. Click selects, double click shows it", (unsigned int)rows.size() );

    static const ImGuiTableFlags FLAGS = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_ScrollY |
                                         ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_Resizable;

    if (ImGui::BeginTable( "ranking", 9, FLAGS ))
    {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "#" );
        ImGui::TableSetupColumn( "Type" );
        ImGui::TableSetupColumn( "Fitness" );
        ImGui::TableSetupColumn( "Gen" );
        ImGui::TableSetupColumn( "Energy" );
        ImGui::TableSetupColumn( "Meals" );
        ImGui::TableSetupColumn( "Age s" );
        ImGui::TableSetupColumn( "Zone" );
        ImGui::TableSetupColumn( "Brain" );
        ImGui::TableHeadersRow();

        for (size_t rank = 0U; rank < rows.size(); rank++)
        {
            Entity&            entity = *rows[rank].entity;
            EntityEnergy&      energy = entity.Energy();
            const bool         marked = (static_cast<codeframe::ObjectNode*>( &entity ) == m_selected);
            const unsigned int side   = entity.GetEngine().GetNetwork().GetSide();

            ImGui::TableNextRow();
            ImGui::TableNextColumn();

            ImGui::PushID( (int)rank );
            char label[16];
            std::snprintf( label, sizeof(label), "%u", (unsigned int)(rank + 1U) );

            if (ImGui::Selectable( label, marked, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick ))
            {
                entity.Selection().Select();

                if (ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ))
                {
                    CenterViewOn( entity );
                }
            }
            ImGui::PopID();

            ImGui::TableNextColumn();
            if ((bool)energy.Predator == true)
            {
                ImGui::TextColored( ImVec4( 1.0F, 0.3F, 0.3F, 1.0F ), "Predator" );
            }
            else
            {
                ImGui::TextUnformatted( "Normal" );
            }
            ImGui::TableNextColumn(); ImGui::Text( "%.0f", rows[rank].fitness );
            ImGui::TableNextColumn(); ImGui::Text( "%d", (int)entity.Generation );
            ImGui::TableNextColumn(); ImGui::Text( "%.0f", (float)energy.Energy );
            ImGui::TableNextColumn(); ImGui::Text( "%u", energy.GetMeals() );
            ImGui::TableNextColumn(); ImGui::Text( "%u", energy.GetAgeSteps() / 60U );
            ImGui::TableNextColumn(); ImGui::Text( "%u", rows[rank].zone );
            ImGui::TableNextColumn(); ImGui::Text( "%ux%u", side, side );
        }

        ImGui::EndTable();
    }

    ImGui::End();
}
