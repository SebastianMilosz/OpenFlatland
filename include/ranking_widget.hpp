#ifndef RANKING_WIDGET_HPP_INCLUDED
#define RANKING_WIDGET_HPP_INCLUDED

#include <imgui.h>
#include <imgui-SFML.h>
#include <sigslot.h>
#include <smartpointer.h>
#include <serializable_object.hpp>

#include <SFML/Graphics/RenderWindow.hpp>

#include "entity_factory.hpp"
#include "environment_zones.hpp"

/*****************************************************************************/
/**
  * @brief Living creatures from the best to the poorest (fitness). A click
  *        selects one for the other views, a double click also moves the
  *        view to it
 **
******************************************************************************/
class RankingWidget : public sigslot::has_slots<>
{
    public:
                 RankingWidget( sf::RenderWindow& window );
        virtual ~RankingWidget() = default;

        void SetEntityFactory( EntityFactory& factory ) { m_entityFactory = &factory; }
        void SetZones( const EnvironmentZones& zones ) { m_zones = &zones; }

        void SetObject( smart_ptr<codeframe::ObjectNode> obj );
        void OnObjectDisposed( smart_ptr<codeframe::ObjectNode> obj ); // lets go of a removed object
        void Draw( const char* title, bool* p_open = nullptr );

    private:
        struct Row
        {
            Entity*  entity;
            float    fitness;
            uint32_t zone;
        };

        void CenterViewOn( Entity& entity );

        sf::RenderWindow&       m_window;
        EntityFactory*          m_entityFactory = nullptr;
        const EnvironmentZones* m_zones         = nullptr;
        codeframe::ObjectNode*  m_selected      = nullptr;   ///< Address only, to mark the row
};

#endif // RANKING_WIDGET_HPP_INCLUDED
