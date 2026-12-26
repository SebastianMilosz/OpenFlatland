#ifndef GENOME_WIDGET_HPP_INCLUDED
#define GENOME_WIDGET_HPP_INCLUDED

#include <imgui.h>
#include <imgui-SFML.h>
#include <sigslot.h>
#include <smartpointer.h>
#include <serializable_object.hpp>

#include "entity_factory.hpp"

#include <vector>

/*****************************************************************************/
/**
  * @brief Genome of the selected creature: every gene within its mutation
  *        range, next to the spread of the living population, plus lineage
  *        and how well the creature does
 **
******************************************************************************/
class GenomeWidget : public sigslot::has_slots<>
{
    public:
                 GenomeWidget() = default;
        virtual ~GenomeWidget() = default;

        void SetEntityFactory( EntityFactory& factory );
        void SetObject( smart_ptr<codeframe::ObjectNode> obj );
        void OnObjectDisposed( smart_ptr<codeframe::ObjectNode> obj ); // lets go of a removed object
        void Draw( const char* title, bool* p_open = nullptr );

    private:
        static constexpr float NAME_WIDTH  = 120.0F;
        static constexpr float VALUE_WIDTH = 70.0F;
        static constexpr float BAR_HEIGHT  = 12.0F;

        // Gene values of the living population
        struct Spread
        {
            float    minValue = 0.0F;
            float    maxValue = 0.0F;
            float    mean     = 0.0F;
            uint32_t count    = 0U;
        };

        static float     BarPosition( const EntityFactory::Gene& gene, const float value );
        static ImU32     GroupColor( const char* group );
        static Spread    PopulationSpread( const EntityFactory::Gene& gene, const std::vector<Entity*>& population );

        void DrawHeader( Entity& entity, const std::vector<Entity*>& population ) const;
        void DrawGene( const EntityFactory::Gene& gene, const float value, const Spread& spread ) const;

        EntityFactory*    m_entityFactory = nullptr;
        smart_ptr<Entity> m_objEntity;
};

#endif // GENOME_WIDGET_HPP_INCLUDED
